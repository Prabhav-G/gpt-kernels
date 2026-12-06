# GPU log

Every rented GPU session, with its cost. The running total is reported at each milestone.

**Cost note:** session costs are the drop in the prepaid balance read right after the pod was deleted (2026-12-05: $10.00 → $9.71). Duration × rate gives $0.34, so the last minutes may not have been billed yet; the bill is checked before the next session.

**Budget cap:** $30 total, set by the project owner on 2026-12-04. Spending stops and the plan is revisited before any session that would take the running total past $30.

| Date | Provider | GPU (hardware ID) | Hours | Rate ($/h) | Cost ($) | Running total ($) | Commit | What was done |
|---|---|---|---|---|---|---|---|---|
| 2026-12-05 | Runpod (Secure Cloud, US-NC-1) | RTX 4090 (HW-1) | 0.38 (00:15–00:38 UTC) | 0.89 | 0.29 | 0.29 | 54135b0 → ba2fd67 | Session 1 (M1 baselines, R-007, R-008) and, on the same pod, M2 CUDA/Triton kernel tests, sanitizers, planted bugs and benchmarks (R-009 to R-013) |
| 2026-12-05 | Runpod (Secure Cloud, EU-RO-1) | RTX 4090 (HW-1) | 0.46 (01:38–02:06 UTC) | 0.89 | 0.40 | 0.69 | 8d7e2a8 | Session 2: M3 verification (R-015 to R-020), resume rehearsal (R-021), data rebuilt on the pod (R-022). Secure Cloud because no Community 4090 on a CUDA 13 host was free for about 1 h of checks (owner's decision). M4 not run: the owner chose to run it later on Community Cloud. Cost = balance drop $9.66 → $9.26 read right after deletion |
| 2026-12-05 | Runpod (Community Cloud) | RTX 4090 (HW-1; driver 580.196.11, CUDA 13.0) | 2.37 (03:08–05:30 UTC) | 0.34 | 0.79 | 1.48 | 75c6257 | Session 3: M3 re-verified for the rewritten CUDA attention (R-024, R-025), data rebuilt and verified, M4 runs 7 of 10 (R-026) before the GPU failed at 05:22 UTC (CUDA initialisation error). Pod started automatically when one was free (owner's instruction) and deleted after the failure. Cost = balance drop $9.24 → $8.45 read right after deletion |
| 2026-12-05 | Runpod (Community Cloud) | RTX 4090 (HW-1; driver 580.126.09, CUDA 13.0) | 2.0 (05:37–07:38 UTC), plus two pods of about 2 min each | 0.34 | 0.73 | 2.21 | 37f1d0b | Session 4: M3 re-verified on the new host with clean benchmarks (R-027), then the 3 M4 runs lost in session 3 (cuda_s3, triton_s3, torch_s1_repeat; deviation approved by the owner) and the final M4 analysis (R-028). The first two pods landed on the host that failed in session 3 (CUDA initialisation error) and were deleted at once; the third was placed with at least 32 vCPUs per GPU to avoid that host. Cost = balance drop $8.45 → $7.73 read right after deletion, including the two short pods |
| 2026-12-05 | Runpod (Community Cloud) | RTX 4090 (HW-1; driver 580.196.11, CUDA 13.0) | about 13.4 (09:49–23:12 UTC), plus nine short pods (seven 4090s on faulty hosts, deleted within about 2 min each; one 3090 set up and used for a short check, under 30 min; one duplicate 3090 deleted at once) | 0.34 (3090: 0.22) | 4.80 | 7.01 | 7cfcbed | Session 5: checks (R-029), then the two M5 main runs on one pod, PyTorch baseline (R-030) and custom CUDA kernels (R-031), each followed by the evaluation. Cost = balance drop $7.71 → $2.91 read right after the pod was deleted, including all the short pods (the main pod alone: $7.57 → $2.91, $4.66) |
| 2026-12-05 to 06 | Runpod (Community Cloud) | RTX 4090 (HW-1; driver 580.126.09, CUDA 13.0) | 1.16 (23:43–00:53 UTC) | 0.34 | 0.40 | 7.41 | 0d40000 | Session 6: M6 final reproduction (R-032): data rebuild, full test suite and M4 run cuda_s1 repeated, bit-identical to R-026. Health check passed on the first pod. Cost = balance drop $2.91 → $2.51 read right after deletion |

## Cost plan

Goal: the lowest total cost that still delivers every result in PLAN.md. Wall-clock time is
not a constraint. Prices were checked in early December 2026 from third-party trackers and
change daily; the deploy screen on the day is what counts.

**One GPU type for everything: RTX 4090 (HW-1).** No A100 or H100 runs.

- What matters is the cost per trained token (price ÷ tokens/s), not the hourly price. The
  4090's dense bf16 peak (165 TFLOP/s) is about 1/6 of an H100's at about 1/7 of the price,
  so the two cost about the same per token. The 4090 wins on rent while idle, debugging and
  compiling, which is most of the kernel-development hours.
- An RTX 3090 is cheaper per hour ($0.22 on RunPod community) but has about 0.43× the 4090's
  bf16 peak (71 TFLOP/s), so it costs more per token at RunPod prices. Session 1 measures the
  4090; the choice is re-checked against the measured tokens/s.
- All kernel benchmarks and the main runs then use the same GPU type, which makes them
  directly comparable. What is lost: no Hopper-specific results; PLAN.md lists the A100/H100
  as optional ("if the budget allows").

**How the rest of the saving is made:**

1. All code is written and CPU-tested on the Mac; a pod runs only finished, committed scripts.
   No editing or reading documentation on a running pod.
2. Every session script runs unattended to the end; the pod is stopped as soon as results
   are copied off. No volumes are kept between sessions (no storage bill).
3. Datasets are tokenized on the Mac (free) and uploaded, not prepared on a GPU pod.
   **Changed 2026-12-05:** the data was tokenized on the Mac (R-014, 314 s), but uploading
   its 4.8 GB from a home connection could keep a pod waiting for longer than rebuilding it.
   The pod now rebuilds it from the same pinned source with `scripts/gpu/data_on_pod.sh`
   (CPU work, run while the GPU does correctness tests) and must reproduce every SHA-256 in the
   committed `data/MANIFEST.md`; any mismatch stops the session.
4. Long training runs (M5) can go on an interruptible instance (Vast.ai), which is usually
   well below on-demand. This is safe because resume is bit-exact on CPU (tests/test_train.py; on the GPU, where some kernels are not deterministic, resume is checked before any interruptible run) and a checkpoint is
   written every 250 steps (≈131M tokens), so an interruption loses at most one interval.
   Interactive and benchmarking sessions stay on-demand, because an interruption there wastes
   the setup time.
5. If Nsight Compute counters are blocked on RunPod, profiling is done in one planned
   session on a provider that allows them, with every profile collected by one script.

**Estimate (RTX 4090, about $0.27–0.34/h on-demand):** the 4090's tokens/s is not measured
yet, so these hours assume 80k–160k tokens/s for the main runs.

| Work | Hours | Cost ($) |
|---|---|---|
| Session 1: environment, tests, baselines | 1 | 0.35 |
| M2: elementwise and reduction kernels, testing and benchmarks | 6–10 | 2–3.5 |
| Profiling session (if needed elsewhere) | 1–2 | 1–2 |
| M3: GEMM study and attention | 6–10 | 2–3.5 |
| M4: equivalence runs | 2–4 | 1–1.5 |
| M5: two 2.5B-token runs (custom kernels and PyTorch baseline) | 9–18 | 3–6 |
| Reruns and mistakes (+50%) | | 5–8 |
| **Total** | | **about $15–25** |

The previous estimate ($60–125) assumed an A100/H100 for the main runs and benchmarks.

## Planned sessions

### Session 1 (M1 baselines): done 2026-12-05 (see the table above)

- **GPU:** RTX 4090, 24 GB (HW-1), RunPod community cloud, on-demand (about $0.34/h), or the
  cheapest reliable 4090 on Vast.ai.
- **Expected:** 1 hour; stop at 1.5 hours. About $0.35.

Work, in order:

1. `scripts/gpu/env_check.sh`: environment, clock-lock permission and whether Nsight Compute
   can read counters. If counters are blocked (`ERR_NVGPUCTRPERM`), M2–M3 profiling moves to
   one planned session elsewhere; nothing else changes.
2. `scripts/gpu/m1_baselines.sh`: the full test suite with the GPU-only shapes, then eager and
   `torch.compile` throughput at micro-batch 8/16/32, with and without fused AdamW (12
   configurations, 30 timed steps each). Out-of-memory configurations are recorded, not retried.
3. Copy `results/` back and stop the pod.

What it decides: the micro-batch size, whether the baseline uses `torch.compile`, and from the
measured tokens/s the hours and cost of the main runs.

### Session 2 (M3 verification, resume rehearsal, M4): planned 2026-12-05

- **GPU:** RTX 4090 (HW-1) on a CUDA 13 host: Community Cloud at $0.34/h if one is free,
  otherwise Secure Cloud at $0.89/h (the owner's decision, 2026-12-05). The pod deletes itself
  2.5 h after it starts unless the deadline is extended (`/root/deadline`).
- **Work, in order** (each step's results copied off as soon as it finishes):
  1. `scripts/gpu/env_check.sh`, then `scripts/gpu/data_on_pod.sh` started in the background.
  2. `scripts/gpu/m3.sh HW-1 <results>`: all tests with saved output (also the Triton rerun
     R-009 asked for), sanitizers on the new kernels, 22 planted bugs, attention and GEMM
     benchmarks, whole-model throughput with the custom attention. About 1.2 h.
  3. `scripts/resume_check.py` for the baseline and the custom arms (M5 preparation). About
     0.25 h.
  4. Only with the owner's go-ahead for its cost: `scripts/gpu/m4.sh <results>`, the ten
     pre-registered equivalence runs (docs/M4_EQUIVALENCE.md). About 2.7 h.
- **Expected:** steps 1–3 about 1.5 h ($0.5 Community, $1.35 Secure); with step 4 about
  4.2 h ($1.4 Community, $3.75 Secure).
- **Outcome:** steps 1–3 took 0.46 h on Secure Cloud ($0.40); step 4 deferred to Community
  Cloud by the owner. The pod's self-deletion did not work (its built-in key is refused by
  `runpodctl`, "Unauthorized"), so the pod was deleted by hand; future sessions do not rely on
  it. Before M4: the CUDA attention runs at 40% of the model's throughput (R-018, R-020), so the
  `cuda` arm's ten-run budget would grow from about 15 to about 36 minutes per run unless the
  kernel is fixed first.

### Session 3 (re-verify the rewritten CUDA attention, then M4): planned

- **GPU:** RTX 4090 (HW-1) on a CUDA 13 host, Community Cloud at $0.34/h only (the owner's
  decision for M4). No self-deletion: the pod is deleted by hand as soon as results are copied.
- **Why step 2 is repeated:** the CUDA tensor-core attention was rewritten after session 2
  (register-resident `mma.sync` fragments instead of WMMA through shared memory; see
  `csrc/attention_tc.cu`). It has passed only a CPU emulation of its index math
  (`tests/test_attention_tc_emulation.py`), so none of R-015 to R-020 applies to it. The
  pre-registration requires every M3 correctness test to pass in the same session as M4.
- **Work, in order** (all driven by `scripts/gpu/session3.sh`, which also picks the M4 arms by
  the rule below; the owner authorised starting the pod as soon as one is free):
  1. `scripts/gpu/env_check.sh`, then `scripts/gpu/data_on_pod.sh` in the background.
  2. `scripts/gpu/m3.sh HW-1 <results>`: all tests, sanitizers, 22 planted bugs, attention and
     GEMM benchmarks, throughput. A failure here stops the `cuda` arm (recorded as not run).
  3. `scripts/gpu/m4.sh <results>`: the ten pre-registered runs and the analysis.
- **Expected:** about 3.2 h, about $1.1, if the rewritten attention brings the `cuda` arm near
  the Triton arm's speed (about 15 minutes per run); about 4.2 h ($1.4) if it does not.
- **Outcome:** 2.37 h, $0.79. Setup took 9 minutes; there was no public SSH address for the
  first minutes, and Runpod's SSH proxy accepts only keys registered on the account, so the
  session waited for the direct address. M3 passed in full (R-024); the CUDA attention is 8–19×
  faster than before (R-025, benchmarks confounded by the data rebuild running at the same
  time). M4: 7 of 10 runs finished, each 15–16 minutes; at 05:22 UTC CUDA stopped initialising on
  the host, so cuda_s3, triton_s3 and torch_s1_repeat did not run (R-026). Lesson: the data
  rebuild must finish before benchmarks start.

### Session 4 (rerun the 3 lost M4 runs): done

- **GPU:** RTX 4090 (HW-1), Community Cloud at $0.34/h, started automatically when one was free
  (owner's instruction); the owner approved rerunning the three lost runs (deviation in
  docs/M4_EQUIVALENCE.md).
- **Work:** `M4_RUNS="cuda_s3 triton_s3 torch_s1_repeat" scripts/gpu/session3.sh <results>`: data
  rebuild first (in the foreground), then all of M3 (required in the same session as M4), then the
  three runs and the analysis over both sessions' results.
- **Outcome:** 2.0 h and $0.73 including two pods on the broken host from session 3 that were
  deleted within about 2 minutes each. The new host was shared and heavily loaded: the data
  rebuild took 31 minutes and pytest 19 minutes (4 minutes in session 3), but training ran at the
  usual speed (about 16 minutes per run, as in session 3). M3 passed in full and the
  benchmarks ran with nothing else of ours running (R-027). Final M4 verdict: neither custom
  backend shown equivalent within ±0.02 nats with 3 seeds (R-028).

### Session 5 (M5 main runs: PyTorch baseline and custom CUDA kernels): done

- **Owner's decision (2026-12-05):** run the baseline and the CUDA arm (not Triton), on Community
  Cloud at $0.34/h only, started automatically when a 4090 on a CUDA 13 host with at least
  32 vCPUs per GPU is free (that filter avoids the host that failed in session 3).
- **Work:** `scripts/gpu/session5.sh <results>`: environment check, data rebuild and SHA-256
  check, the full test suite (the CUDA run is skipped if a CUDA test fails), the resume
  rehearsal for both arms, then `scripts/gpu/m5.sh baseline` and `scripts/gpu/m5.sh cuda`
  (2,516,582,400 tokens each, then the evaluation).
- **Expected (from session-4 throughput):** baseline 127,190 tok/s → 5.50 h; CUDA 116,100 tok/s
  → 6.02 h; plus about 1 h of setup, data, tests and evaluation: about 12.5–13 h, about
  $4.3–4.4. A shared host may be slower. **Hard stop at 17 h (about $5.8)**; the plan is
  revisited before spending more.
- **Interruptions:** checkpoints every 250 steps; the results directory is copied off about
  every 10 minutes and the current checkpoint about every hour, so a lost host costs at most
  about 1 h and the run resumes on a new pod (resume is checked in R-021 and again this session).
- **Change before start (2026-12-05, 08:49 UTC):** no working Community 4090 could be had. In
  about 45 minutes of checks one was taken before the pod could be created and the two that
  were created were on hosts where CUDA does not
  initialise ("CUDA unknown error"; drivers 580.196.07 and 580.178.04, 144 and 152 cores); both
  were deleted about 2 minutes after creation. The owner then asked for anything that works,
  weighing price over time. The runs go on a **Community RTX 3090 (HW-2) at $0.22/h**. The
  3090 has not been timed for this model; its speed is read from the first training steps and
  the session is stopped and revisited if the projected total passes $7 (the prepaid balance is
  $7.71). Both arms run on the same 3090, so the baseline-versus-CUDA comparison is on one
  machine; no M5 number is compared with a 4090 number. The custom kernels were verified on
  the 4090 (sm_89) only; the full test suite runs first on the 3090 (sm_86) and gates the CUDA
  arm as before.
- **Reversed (2026-12-05, about 09:17 UTC):** the owner chose to keep the hardware consistent
  and wait for a working Community 4090. The 3090 pod (set up at 08:54) was deleted without
  running M5; it was used only for a short throughput check (not a logged result: the output was
  not kept): baseline about 63,700 tok/s and CUDA arm about 58,100 tok/s, which would have meant
  about 24 h and $5.3. Three more Community 4090s offered in the meantime were on hosts where
  CUDA does not initialise (drivers 580.178.04, 595.91.07) and were deleted about 2 minutes after
  creation. M5 stays on HW-1 (RTX 4090).
- **Outcome:** both runs finished without interruption on pod 09:49–23:12 UTC (about 13.4 h,
  $4.66; $4.80 with the short pods): checks 09:53–10:28, baseline 10:28–16:28, CUDA arm
  16:28–22:52, then the copy-off of results and checkpoints. Measured throughput was lower than
  the session-4 figures used for the estimate (118,078 and 110,098 tok/s against 127,190 and
  116,100), so the training took 5.98 h and 6.40 h instead of 5.50 h and 6.02 h; the total stayed
  under the 17 h hard stop. Results: R-029 to R-031.
- **Why the Community 4090s failed:** on each faulty host `nvidia-smi` listed the GPU (idle, no
  memory used) but CUDA initialisation returned error 999 (CUDA_ERROR_UNKNOWN), and
  `nvidia-smi -q` reported "GPU Recovery Action: Reboot", that is, a GPU left in a faulted state
  that only a host reboot clears. Because such a GPU stays idle, it keeps being offered as free,
  which is why the same hosts came back repeatedly. Every new pod is now checked for this within
  about 2 minutes (`nvidia-smi -q | grep "GPU Recovery Action"` and a `cuInit` call) and deleted
  if either check fails.


### Session 6 (M6 final reproduction): done

- **Plan:** one Community RTX 4090 at $0.34/h, about 1 h, about $0.35–0.50: `scripts/gpu/repro.sh`
  (environment check, data rebuild and SHA-256 check, full test suite, M4 run cuda_s1 repeated).
- **Outcome:** pod 23:43–00:53 UTC (1.16 h, $0.40). The health check passed on the first pod
  (GPU Recovery Action None, `cuInit` 0). Data rebuild 23:46–00:16, tests 00:16–00:35, cuda_s1
  00:35–00:51. The log matches R-026 bit for bit (R-032). Running total $7.41 of the $30 cap.
