#!/usr/bin/env python3
"""Tokenize a fixed prefix of FineWeb-Edu into uint16 shards and record their hashes.

The dataset is streamed in its published order at a pinned revision, so the same arguments
always give byte-identical shards. Shard 0 is the validation shard.

    uv run --extra data python scripts/prepare_data.py --out data/fineweb_edu \
        --total-tokens 2600000000
    uv run python scripts/prepare_data.py --out data/fineweb_edu --verify
"""

from __future__ import annotations

import argparse
import itertools
import multiprocessing as mp
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gptk.data import sha256_file, write_shards  # noqa: E402

MANIFEST = ROOT / "data" / "MANIFEST.md"
DATASET = "HuggingFaceFW/fineweb-edu"
SUBSET = "sample-10BT"

_enc = None


def _encode(text: str) -> list[int]:
    global _enc
    if _enc is None:
        import tiktoken

        _enc = tiktoken.get_encoding("gpt2")
    return _enc.encode_ordinary(text)


def resolve_revision(revision: str | None) -> str:
    if revision:
        return revision
    from huggingface_hub import HfApi

    return HfApi().dataset_info(DATASET).sha


def write_manifest(manifest: Path, out: Path, infos, revision: str, args) -> None:
    import tiktoken

    rows = "\n".join(
        f"| {i.name} | {i.split} | {i.tokens:,} | {i.bytes:,} | `{i.sha256}` |" for i in infos
    )
    total = sum(i.tokens for i in infos)
    manifest.write_text(f"""# Data manifest

Data files are not committed. Each shard is little-endian uint16 GPT-2 BPE tokens; every
document starts with token 50256. `scripts/prepare_data.py` writes this table, and
`scripts/prepare_data.py --verify` checks the files on disk against it.

Source: `{DATASET}`, subset `{SUBSET}`, split `train`, revision `{revision}`, streamed in
published order. Tokenizer: tiktoken {tiktoken.__version__} `gpt2`. Directory: `{out}`.
Command: `scripts/prepare_data.py --out {out} --total-tokens {args.total_tokens} \
--shard-tokens {args.shard_tokens} --val-tokens {args.val_tokens} --revision {revision}`

Total: {total:,} tokens in {len(infos)} shards (validation: shard 0, {infos[0].tokens:,} tokens).

| Shard | Split | Tokens | Bytes | SHA-256 |
|---|---|---|---|---|
{rows}
""")


def verify(manifest: Path, out: Path) -> int:
    rows = re.findall(
        r"^\| (\S+\.bin) \| \w+ \| ([\d,]+) \| ([\d,]+) \| `([0-9a-f]{64})` \|$",
        manifest.read_text(),
        re.MULTILINE,
    )
    if not rows:
        print("manifest has no shards", file=sys.stderr)
        return 1
    bad = 0
    for name, _tokens, nbytes, sha in rows:
        p = out / name
        if not p.exists():
            print(f"MISSING {name}")
            bad += 1
            continue
        ok = p.stat().st_size == int(nbytes.replace(",", "")) and sha256_file(p) == sha
        print(f"{'OK ' if ok else 'BAD'} {name}")
        bad += not ok
    print(f"{len(rows) - bad}/{len(rows)} shards match the manifest")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--total-tokens", type=int, default=2_600_000_000)
    ap.add_argument("--shard-tokens", type=int, default=100_000_000)
    ap.add_argument("--val-tokens", type=int, default=10_000_000)
    ap.add_argument("--revision", default=None, help="dataset commit; default: current head")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    args = ap.parse_args()
    if args.verify:
        return verify(args.manifest, args.out)

    from datasets import load_dataset

    revision = resolve_revision(args.revision)
    print(f"{DATASET}/{SUBSET} at revision {revision}")
    ds = load_dataset(DATASET, name=SUBSET, split="train", streaming=True, revision=revision)
    texts = (row["text"] for row in ds)
    t0 = time.time()
    done = 0

    def progress(it):
        nonlocal done
        for toks in it:
            done += len(toks) + 1
            if done // 10_000_000 != (done - len(toks) - 1) // 10_000_000:
                rate = done / (time.time() - t0)
                print(f"{done / 1e6:,.0f}M tokens, {rate / 1e6:.2f}M tok/s", flush=True)
            yield toks

    def tokenized(pool):
        # Bounded batches: Pool.imap would read the whole (10B-token) input stream eagerly in
        # a background thread. pool.map keeps document order.
        batch = 64 * args.workers
        it = iter(texts)
        while chunk := list(itertools.islice(it, batch)):
            yield from pool.map(_encode, chunk, chunksize=16)

    with mp.Pool(args.workers) as pool:
        infos = write_shards(
            progress(tokenized(pool)),
            args.out,
            args.shard_tokens,
            args.val_tokens,
            total_tokens=args.total_tokens,
        )
    write_manifest(args.manifest, args.out, infos, revision, args)
    print(f"wrote {len(infos)} shards in {time.time() - t0:.0f} s; manifest: {args.manifest}")
    return 0


if __name__ == "__main__":
    code = main()
    # Abandoning the dataset stream part-way leaves pyarrow I/O threads that deadlock in
    # Arrow's thread-pool destructor at interpreter exit (observed on macOS, pyarrow 26).
    # Everything is written and closed by now, so skip the C-level teardown.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
