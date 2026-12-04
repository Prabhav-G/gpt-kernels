# GPU session runbook

Every session follows the same steps, so results are traceable and no paid time is wasted.

## Before renting

1. Commit and push everything the session will run; note the commit hash.
2. Write the plan in `docs/GPU_LOG.md` (planned work, GPU type, expected hours, budget left).

## On the machine

1. **Get the code.** The repository is private. Either
   - copy a bundle from the Mac: `git bundle create gptk.bundle main`, `scp` it over, then
     `git clone gptk.bundle gpt-kernels`; or
   - clone over HTTPS with a fine-grained, read-only GitHub token for this repository only,
     entered by the account owner and revoked after the session.
2. **Install.** `curl -LsSf https://astral.sh/uv/install.sh | sh`, then
   `uv sync --extra gpu` (add `--extra data` only on a data-preparation session).
3. **Record the environment and check the profiler:**
   `scripts/gpu/env_check.sh results/<YYYY-MM-DD>-<gpu>`. The first time each GPU type is
   used, add a row to `docs/HARDWARE.md` with the datasheet peaks and their source.
4. **Run the session script,** for example `scripts/gpu/m1_baselines.sh HW-1 results/<dir>`.
   Long runs go inside `tmux`, so a dropped SSH connection does not stop them.
5. **Copy results back** (`scp -r` the results directory) and stop the instance. Stopping
   ends GPU billing; deleting the volume ends storage billing.

## After the session

1. Add the session to `docs/GPU_LOG.md` (hours and cost from the provider's bill).
2. Commit the raw results under `results/` and add `RESULTS_LOG.md` rows citing them.
