# GPU log

Every rented GPU session, with its cost. The running total is reported at each milestone.

**Budget cap:** not yet set.

| Date | Provider | GPU (hardware ID) | Hours | Rate ($/h) | Cost ($) | Running total ($) | Commit | What was done |
|---|---|---|---|---|---|---|---|---|

## Planned sessions

### Session 1 (M1 baselines): planned, not yet run

| | Part A | Part B |
|---|---|---|
| GPU | RTX 4090, 24 GB (HW-1) | H100 SXM5, 80 GB (HW-2) |
| Provider | RunPod, community cloud | RunPod |
| Expected hours | 1.5 (stop at 2) | 0.5 (stop at 0.75) |
| Expected rate | about $0.34/h | about $2–3/h |
| Expected cost | about $0.70 | about $1.50 |

Work, in order (both parts run the same steps):

1. `scripts/gpu/env_check.sh`: environment, clock-lock permission and whether Nsight Compute
   can read counters. If counters are blocked (`ERR_NVGPUCTRPERM`), M2–M3 profiling moves to
   one session on a full VM elsewhere; nothing else changes.
2. `scripts/gpu/m1_baselines.sh`: the full test suite with the GPU-only shapes, then eager and
   `torch.compile` throughput at micro-batch 8/16/32, with and without fused AdamW (12
   configurations, 30 timed steps each). Out-of-memory configurations are recorded, not retried.
3. Copy `results/` back and stop the pod.

What it decides: the micro-batch size, whether the baseline uses `torch.compile`, and
(from the H100 tokens/s) the token budget and cost of the main run in M5. Part B can be
skipped if the main run will not use an H100.
