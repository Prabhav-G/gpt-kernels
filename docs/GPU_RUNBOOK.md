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
   The CUDA extension must be built with the same CUDA major version as PyTorch
   (`torch.version.cuda`; 13.2 with the locked PyTorch 2.15). If the image's toolkit differs,
   install the matching one from NVIDIA's apt repository, for example
   `apt-get install -y cuda-nvcc-13-2 cuda-cudart-dev-13-2 cuda-sanitizer-13-2 cuda-crt-13-2
   cuda-nvrtc-dev-13-2 libcublas-dev-13-2 libcusparse-dev-13-2 libcusolver-dev-13-2
   cuda-profiler-api-13-2 cuda-nvtx-13-2`, and run everything with
   `CUDA_HOME=/usr/local/cuda-13.2` and `PATH=<repo>/.venv/bin:/usr/local/cuda-13.2/bin:$PATH`
   (the build needs the environment's `ninja`).
3. **SSH from the Mac.** If the owner's key has a passphrase, create a throwaway key for the
   session in a scratch directory, add its public key to the pod's `authorized_keys` with
   `exec-pod`, and delete the key after the session. Nobody types a passphrase for the owner.
4. **Record the environment and check the profiler:**
   `scripts/gpu/env_check.sh results/<YYYY-MM-DD>-<gpu>`. The first time each GPU type is
   used, add a row to `docs/HARDWARE.md` with the datasheet peaks and their source.
5. **Data, if the session trains on it:** `scripts/gpu/data_on_pod.sh results/<dir>` rebuilds
   the shards from the pinned source and checks every hash against `data/MANIFEST.md`. Before
   the first long (interruptible) training run on a machine, run
   `python scripts/resume_check.py --arm <arm>` for each arm that will be trained.
6. **Run the session script,** for example `scripts/gpu/m1_baselines.sh HW-1 results/<dir>`.
   Long runs go inside `tmux`, so a dropped SSH connection does not stop them.
   `compute-sanitizer`: memcheck, racecheck and synccheck may be limited to this project's
   kernels (`--kernel-name kns=gptk`); initcheck must not be, because it then misses the
   writes made by PyTorch's kernels and reports their outputs as uninitialized.
7. **Copy results back** (`scp -r` the results directory) and stop the instance. Stopping
   ends GPU billing; deleting the volume ends storage billing.

## After the session

1. Add the session to `docs/GPU_LOG.md` (hours and cost from the provider's bill).
2. Commit the raw results under `results/` and add `RESULTS_LOG.md` rows citing them.
