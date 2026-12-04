# Results log (append-only)

Rules:
- Every number that may appear in the README, the docs or a resume gets a row here **when it is measured**.
- Never edit a row. If a result is superseded (bug found, harness changed), add a new row that cites the old one, and mark the old one `SUPERSEDED by R-xxx`; that marker is the only edit allowed.
- Every row has the date, milestone, the exact command, the commit, the hardware ID (see `docs/HARDWARE.md`) and the path to the raw output under `results/`.
- Timings give the number of runs as median [min, max].
- Record negative results and failed hypotheses too.

| ID | Date | Milestone | Metric | Value | Units | Runs (median [min, max]) | Commit | Hardware | Command | Raw output | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R-001 | 2026-12-03 | M1 | Reference model with released GPT-2 small weights vs Hugging Face `transformers` GPT-2, logits on 2×200 random tokens | max abs diff **2.842e-13** (fp64); 1.831e-04 (fp32, max abs logit 115.62); padded vocabulary logits exactly 0 | logits | 1 run (deterministic) | d68250b | HW-0 | script recorded at the top of the raw output file; same check as `tests/test_gpt2_compat.py` | results/m0/gpt2_logit_agreement.txt | transformers 5.26.0, torch 2.15.0, CPU. Correctness check only |
| R-002 | 2026-12-03 | M0 | Tolerance calibration: factor of PyTorch's error needed by 5 correct alternative implementations, and factor below which 11 planted bugs are caught | controls need at most **2.09** (fp32 chunked-sum LayerNorm, large-mean input) and 1.68 (fp32 explicit-softmax attention); smallest fp32 bug factor **79.8** (eps outside sqrt), all others ≥ 3.64e+03; bf16 bugs caught below 0.174 / 3.83 / 1.07 / 4.46e-05 for the four subtle ones | factor | 1 run (deterministic) | 0fc9869 | HW-0 | `uv run python scripts/calibrate_tolerance.py` | results/m0/tolerance_calibration.txt | Basis for the factor-4 rule (DESIGN.md 4.2 change log, approved by the project owner). CPU `torch` backend only; real kernels are checked on GPU |
| R-003 | 2026-12-03 | M0 | Planted bugs caught by the kernel harness at factor 4 | fp32: **11 / 11**; bf16: **7 / 11** (missed as expected: erf GELU, wrong GELU constant, unbiased variance, eps outside sqrt); correct controls accepted: **10 / 10** (5 implementations × 2 dtypes) | bugs | 1 run (deterministic) | 0fc9869 | HW-0 | `uv run pytest -v tests/test_kernel_harness.py` | results/m0/planted_bugs_pytest.txt | 32 tests passed (22 planted-bug cases, 10 controls) |
