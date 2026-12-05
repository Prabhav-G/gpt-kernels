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
* `triton`: Triton kernels (`gptk/ops/triton_ops.py`).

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
err(y_k) ≤ 4 · err(y_torch) + err(round_D(r))
```

where `y_torch` is PyTorch's own result in the same dtype `D` on the same inputs, against the same
fp64 reference `r`, and `round_D(r)` is the reference rounded to the output dtype. Reasoning:

* The bound is relative to PyTorch's own error, so it adapts to each op's conditioning instead of
  being a guessed constant, which is what the plan requires for bf16.
* `err(round_D(r))` is the error of the correctly rounded answer, the least any implementation
  can achieve. It lets a kernel differ from an exact PyTorch result by output rounding alone,
  with no hand-picked constant.
* The factor **4** was calibrated before any kernel existed (section 4.4 and the change log):
  correct implementations written differently from PyTorch needed up to 2.09×, and the
  subtlest planted fp32 bug is only accepted above 79.8×.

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

Before any kernel exists, `tests/test_kernel_harness.py` plugs implementations into the `cuda`
slot of the registry and runs them through the same harness:

* **11 planted bugs** (erf instead of tanh GELU, a wrong GELU constant, unbiased variance,
  one-pass `E[x²] − E[x]²` variance, eps outside the square root, missing bias gradient, no
  max-subtraction in the softmax, sum instead of mean, causal mask off by one, wrong attention
  scale, no mask). Every one must be caught in fp32. In bf16, four of them change the output by
  no more than about 4× PyTorch's own bf16 error and cannot be caught by any fair bf16
  tolerance; the test records exactly which. This is why every kernel is also tested in fp32.
* **5 correct controls** written differently from PyTorch (fp32 formulas, chunked sums like a
  warp reduction, another association order, explicit softmax). Every one must pass.

`scripts/calibrate_tolerance.py` prints, for each control, the factor it needs and, for each
bug, the factor below which it is caught; its output is logged in `RESULTS_LOG.md`.

Once real kernels exist, a small bug is also planted in each kernel's own source (wrong index,
missing `__syncthreads()`/barrier, off-by-one mask) and the suite must fail. The number caught is
logged, and `git diff` must be clean afterwards.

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

**Token budget (fixed 2026-12-05, before any M5 run):** 4,800 steps × 524,288 tokens =
**2,516,582,400 tokens** per run, with 200 warm-up steps and the cosine decay ending at step
4,800, seed 1337 (the defaults in `gptk/train.py`; `scripts/gpu/m5.sh` spells them out).

* Data: the 26 training shards hold 2,590,000,000 tokens, which give 2,529,290 windows of
  1,024 targets (`TokenWindows`: windows never span shards and each token is a target at most
  once; counted on the prepared data). A run uses 4,800 × 512 = 2,457,600 windows, 97.2% of
  them, in one pass of the seeded order, so **no token is a training target twice**.
* Time at the measured RTX 4090 throughput (R-007, R-013; micro-batch 16):
  `torch.compile` baseline 127,129 tokens/s → 19,796 s = **5.5 h**; custom CUDA kernels in
  eager mode 120,932 tokens/s → 20,810 s = **5.8 h** (measured with PyTorch attention; the custom
  attention is timed in M3). Validation (every 250 steps, 2,048 windows) adds under 1%.
* Cost per run: about $1.9–2.0 at $0.34/h (Community Cloud), about $4.9–5.2 at $0.89/h
  (Secure Cloud). Two runs (baseline and custom kernels) fit the $30 cap either way.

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

## 8. Evaluation

Fixed before any model is scored. Everything here is computed by `python -m gptk.evaluate` on
the files pinned in `gptk/eval_data.py` (downloaded from exact commits and checked by SHA-256).

| Task | Split | Items | License | Prompt | Metrics |
|---|---|---|---|---|---|
| ARC-Easy | test | 2,376 | CC BY-SA 4.0 | `Question: {question}\nAnswer:` + ` {choice}` | acc, acc_norm |
| PIQA | validation | 1,838 | AFL 3.0 | `Question: {goal}\nAnswer:` + ` {solution}` | acc, acc_norm |
| LAMBADA (OpenAI version) | test | 5,153 | MIT | passage up to the last space + ` {last word}` | acc, ppl |

* **Multiple choice:** every answer is scored by the log-likelihood of its tokens given the
  prompt. `acc` picks the highest total; `acc_norm` the highest mean per answer token.
  **`acc_norm` is the headline number** for ARC-Easy and PIQA. Normalizing by tokens differs
  from lm-evaluation-harness (which normalizes by bytes), so published numbers are not directly
  comparable; the comparison point is the released GPT-2 small scored by this same code.
* **LAMBADA:** `acc` counts a passage correct only if greedy decoding reproduces every token of
  the last word (with its leading space). `ppl = exp(mean over passages of the last word's total
  negative log-likelihood)`. **`acc` is the headline number.**
* **Softmax over the real vocabulary only** (the first 50,257 logits), so padded columns never
  take probability mass. Contexts longer than 1,024 tokens keep their end.
* **Uncertainty:** 95% Wilson intervals on every accuracy; chance level is reported with each
  multiple-choice result (ARC-Easy averages over 3-5 answers per question; PIQA is 50%).
* **Reference points:** the released GPT-2 small weights (loaded into this model, checked
  against the Hugging Face implementation, R-001), and the PyTorch-baseline model trained here.
* Models are scored in fp32. A difference between two models is called significant only if
  a paired test on the same items (McNemar's exact test for accuracies) gives p < 0.05.

HellaSwag, named in the original plan, is not used: its GitHub source was removed after a
copyright notice concerning the WikiHow text it contains (decision recorded 2026-12-03).

## Change log

| Date | Change | Reason |
|---|---|---|
| 2026-12-03 | Initial version | — |
| 2026-12-03 | Section 8 added: ARC-Easy, PIQA and LAMBADA replace HellaSwag | HellaSwag's source repository was taken down after a copyright notice over its WikiHow-derived text; the project owner chose openly licensed tasks. Written before any model was scored |
| 2026-12-03 | Pass rule (4.2): floor `floor_D · max(1, max abs r)` replaced by `err(round_D(r))`; factor 2 → 4; section 4.4 rewritten | Calibration with planted bugs and correct controls, before any kernel was written or tested. The old floor allowed about 12× PyTorch's bf16 error (bound 9.4e-2 vs PyTorch 7.8e-3 on GELU). Factor 2 rejected a correct chunked-sum fp32 LayerNorm (needed 2.09× on large-mean inputs). Approved by the project owner. Data: `results/m0/tolerance_calibration.txt` |
| 2026-12-05 | Triton kernels live in `gptk/ops/triton_ops.py` (one module, like the other backends), not `gptk/triton_ops/`; the shared autograd wrappers are in `gptk/ops/_functions.py` | Matches the op registry's module layout. No change to any test, tolerance or metric |
| 2026-12-05 | Section 6: token budget fixed at 2,516,582,400 tokens per run (4,800 steps) | Measured throughput (R-007, R-013) and the $30 cap; written before any M5 run. No change to any test, tolerance or metric |
