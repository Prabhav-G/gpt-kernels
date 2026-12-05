# M4: pre-registered equivalence test

**Registered 2026-12-05, before any M4 run.** Everything below (runs, endpoint, margin, test,
decision rule, failure rules) is fixed now. Results go to `RESULTS_LOG.md` whatever they are.
Any departure is recorded in the deviations table at the end, with its reason, and is never
made after seeing an M4 result in order to change a conclusion.

## Question

Does training GPT-2 small with this project's kernels give the same model quality as training
it with PyTorch? The kernels pass per-op tests (M2, M3), but small numerical differences
compound over thousands of optimizer steps, so the whole training run is tested too.

The runs cannot be bit-identical (bf16 arithmetic in a different order changes the
trajectory), so the question is one of **equivalence within a margin**, not equality.

## Arms

| Arm | Ops | Optimizer | Compiled | Command flags |
|---|---|---|---|---|
| `torch` (reference) | PyTorch (cuBLAS, SDPA attention) | torch.optim.AdamW, fused | yes | `--ops torch --compile --fused-adamw` |
| `cuda` | all five CUDA ops (GELU, bias+residual, LayerNorm, cross-entropy, attention) | the CUDA AdamW kernel | no | `--ops cuda --adamw-backend cuda` |
| `triton` | all five Triton ops | the Triton AdamW kernel | no | `--ops triton --adamw-backend triton` |

The reference is the configuration the M5 baseline will use (fastest measured PyTorch
configuration, R-007). The custom arms run eagerly, as in M5 (compiling around them did not
help, R-013). Matrix multiplies use cuBLAS in every arm.

An arm runs only if its backend passed every M3 correctness test in the same session; an arm
left out is reported as not run, with the reason.

## Runs

Common settings: GPT-2 small (124M), sequence length 1024, 524,288 tokens per step
(micro-batch 16 × 32 accumulation steps), **200 steps** (104.9M tokens), learning rate 6e-4
with 20 warm-up steps and cosine decay to 10% at step 200, weight decay 0.1, gradient
clipping 1.0, bf16 autocast, data `data/fineweb_edu` as pinned by `data/MANIFEST.md`.
Validation every 50 steps on the first 4,096 windows of the validation shard (4.2M tokens).

The seed sets both the initialization and the data order. Seeds 1, 2 and 3, run in this
order, to spread any drift of the machine over all arms:

1. `torch_s1`, `cuda_s1`, `triton_s1`
2. `torch_s2`, `cuda_s2`, `triton_s2`
3. `torch_s3`, `cuda_s3`, `triton_s3`
4. `torch_s1_repeat` (same settings as `torch_s1`: measures the run-to-run variation of the
   reference itself, which is not deterministic on the GPU)

All ten runs: `scripts/gpu/m4.sh results/<session>`. Analysis: `python -m gptk.equivalence`.

## Primary endpoint and test

**Endpoint:** validation loss after the last step (step 200, logged as step 199), in nats per
token.

**Pairing:** run `b_s` with `torch_s` (same seed, so same initialization and data order).
For each custom backend b, the paired differences are d_s = L(b_s) − L(torch_s), s = 1, 2, 3.

**Margin:** δ = **0.02 nats**. A loss difference of 0.02 nats is a factor e^0.02 ≈ 1.02 in
perplexity, a 2% difference. It was chosen without data from runs of this length; it is not a
claim about which differences matter for M5, only the largest difference this test will call
"the same".

**Test:** two one-sided t-tests (TOST) at α = 0.05 on the mean of d_s: backend b is
**equivalent** if the 90% confidence interval of the mean, mean ± t(0.95, 2) · sd / √3 with
t(0.95, 2) = 2.920, lies entirely inside (−0.02, +0.02). Otherwise the result is **not shown
equivalent**, reported with its interval (it may be an inconclusive interval or a real
difference; the interval says which). Each backend is a separate claim; no multiplicity
correction is applied, because each claim stands alone and requires its own interval to pass.

**Power, stated in advance:** with three seeds the interval's half-width is 1.69 × the
standard deviation of the paired differences. Equivalence can therefore be shown only if
|mean| + 1.69 sd < 0.02, for example if sd ≤ 0.010 and the mean is near zero.

## Secondary results (descriptive; no decision is drawn from them)

* Mean paired difference at steps 50, 100 and 150.
* Seed-to-seed standard deviation of the reference's final loss.
* Run-to-run variation of the reference: L(`torch_s1_repeat`) − L(`torch_s1`).
* Training throughput (tokens/s) of each arm, from the run logs.

## Failure rules

* A non-finite training loss in a run fails that run's arm: the backend is not shown
  equivalent.
* A run that crashes (an exception, out of memory, a lost machine) is rerun once with identical
  settings. If it crashes again, the arm is incomplete and not shown equivalent. Both attempts
  are kept in the results.
* No seed is added, dropped or replaced, and no run is repeated, except as above.
* If the reference arm itself cannot complete, the test is not performed and that is reported.

## What a pass does and does not show

A pass shows that, over 105M tokens, training with the custom kernels ends within 2% perplexity
of PyTorch at this scale, with 3 seeds. It does not show equality, behaviour over the full
2.5B-token run (M5 compares those final models on the evaluations in DESIGN.md section 8), or
anything about other models or hardware.

## Deviations

| Date | Deviation | Reason |
|---|---|---|
| 2026-12-05 | The three runs not completed in session 3 (`cuda_s3`, `triton_s3`, `torch_s1_repeat`) are run in a new session on another RTX 4090 (Community Cloud), after the M3 correctness tests pass again there. The analysis reads both sessions' runs (`python -m gptk.equivalence <session 3>/m4 <session 4>/m4`). For seed 3, `torch_s3` and the custom runs are therefore on different machines of the same GPU model | The GPU of the session 3 machine stopped working at 05:22 UTC (CUDA initialisation failed; R-026). The failure rule's single rerun happened on the same broken machine within seconds, so neither attempt trained a step: the rule's intent (a lost machine is rerun once) was not met. Decided by the project owner after R-026 was logged; seeds 1–2 and `torch_s3` had been seen, and the decision does not depend on them. The incomplete result (R-026) stays in the log |
