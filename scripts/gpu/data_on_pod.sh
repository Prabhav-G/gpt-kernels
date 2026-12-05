#!/usr/bin/env bash
# Rebuild the training data on the pod from the pinned source, instead of uploading 4.8 GB,
# and prove it is the same data: every shard must match the SHA-256 in data/MANIFEST.md
# (committed from the Mac run, R-014). Took 314 s on the Mac.
# Usage: scripts/gpu/data_on_pod.sh results/<session>
set -euo pipefail
OUT=${1:?results dir}
cd "$(dirname "$0")/../.."
mkdir -p "$OUT"
if uv run --extra data python scripts/prepare_data.py --out data/fineweb_edu --verify \
     > "$OUT/data_verify_before.txt" 2>&1; then
  echo "data already present and verified"; tail -1 "$OUT/data_verify_before.txt"; exit 0
fi
# write the pod's own manifest beside the results; the committed one stays the reference
uv run --extra data python scripts/prepare_data.py --out data/fineweb_edu \
  --total-tokens 2600000000 --revision 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9 \
  --manifest "$OUT/MANIFEST.pod.md" > "$OUT/data_prepare.txt" 2>&1
uv run --extra data python scripts/prepare_data.py --out data/fineweb_edu --verify \
  | tee "$OUT/data_verify.txt" | tail -1
grep -q "^27/27 shards match" "$OUT/data_verify.txt" || { echo "DATA DIFFERS"; exit 1; }
