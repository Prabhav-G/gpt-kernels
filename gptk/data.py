"""Token shards and deterministic batches (docs/DESIGN.md section 7).

A shard is a flat file of little-endian uint16 token ids. Batches are a pure function of
(seed, step, micro-step), so resuming a run needs nothing but the step number.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from gptk.config import EOT_TOKEN

TOKEN_DTYPE = np.dtype("<u2")


# ---------------------------------------------------------------- writing shards


@dataclass
class ShardInfo:
    name: str
    split: str
    tokens: int
    bytes: int
    sha256: str


def sha256_file(path: str | os.PathLike, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def write_shards(
    docs: Iterable[list[int]],
    out_dir: str | os.PathLike,
    shard_tokens: int,
    val_tokens: int,
    total_tokens: int | None = None,
    prefix: str = "shard",
    eot: int = EOT_TOKEN,
) -> list[ShardInfo]:
    """Write documents (already tokenized, without separators) into shards.

    Every document is preceded by `eot` (GPT-2's end-of-text token by default). Shard 0 is the
    validation shard and holds exactly `val_tokens` tokens; the training shards hold
    `shard_tokens` each, the last possibly fewer.
    Documents are split across shard boundaries. Stops after `total_tokens` tokens if given.
    """
    if shard_tokens <= 0 or val_tokens <= 0:
        raise ValueError("shard sizes must be positive")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    infos: list[ShardInfo] = []
    buf = np.empty(max(shard_tokens, val_tokens), dtype=TOKEN_DTYPE)
    fill = 0
    written = 0

    def capacity() -> int:
        return val_tokens if not infos else shard_tokens

    def flush() -> None:
        nonlocal fill
        idx = len(infos)
        split = "val" if idx == 0 else "train"
        path = out / f"{prefix}_{idx:04d}.bin"
        tmp = path.with_suffix(".tmp")
        buf[:fill].tofile(tmp)
        os.replace(tmp, path)
        infos.append(ShardInfo(path.name, split, fill, fill * 2, sha256_file(path)))
        fill = 0

    done = False
    for doc in docs:
        toks = np.asarray([eot, *doc], dtype=np.int64)
        if toks.max(initial=0) >= 1 << 16 or toks.min(initial=0) < 0:
            raise ValueError("token id does not fit in uint16")
        toks = toks.astype(TOKEN_DTYPE)
        pos = 0
        while pos < len(toks):
            take = min(capacity() - fill, len(toks) - pos)
            if total_tokens is not None:
                take = min(take, total_tokens - written)
            buf[fill : fill + take] = toks[pos : pos + take]
            fill += take
            pos += take
            written += take
            if fill == capacity():
                flush()
            if total_tokens is not None and written >= total_tokens:
                done = True
                break
        if done:
            break
    if fill:
        flush()
    return infos


# ---------------------------------------------------------------- reading batches


def open_shard(path: str | os.PathLike) -> np.ndarray:
    size = os.path.getsize(path)
    if size % 2:
        raise ValueError(f"{path}: odd byte count, not a uint16 shard")
    return np.memmap(path, dtype=TOKEN_DTYPE, mode="r")


class TokenWindows:
    """Non-overlapping windows of T+1 tokens over a list of shards.

    Window k of a shard covers tokens [k·T, k·T + T] (inputs are the first T, targets the last
    T), so every token after the first is a target exactly once. Windows never span shards.
    """

    def __init__(self, paths: list[str | os.PathLike], seq_len: int):
        if not paths:
            raise ValueError("no shards given")
        self.seq_len = seq_len
        self.shards = [open_shard(p) for p in paths]
        counts = [max(0, (len(s) - 1) // seq_len) for s in self.shards]
        self.offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self.n = int(self.offsets[-1])
        if self.n == 0:
            raise ValueError("shards too small for one window")

    def __len__(self) -> int:
        return self.n

    def window(self, i: int) -> np.ndarray:
        s = int(np.searchsorted(self.offsets, i, side="right") - 1)
        k = i - int(self.offsets[s])
        T = self.seq_len
        return self.shards[s][k * T : k * T + T + 1]

    def fingerprint(self) -> dict:
        return {
            "windows": self.n,
            "seq_len": self.seq_len,
            "shard_tokens": [len(s) for s in self.shards],
        }


class TrainBatches:
    """Batches as a pure function of (seed, step, micro-step).

    The window order is a seeded permutation, regenerated per epoch with seed (seed, epoch).
    Micro-batch m of step s takes positions (s·A + m)·B ... (s·A + m)·B + B − 1 in that order.
    """

    def __init__(self, windows: TokenWindows, micro_batch: int, accum: int, seed: int):
        self.w = windows
        self.B = micro_batch
        self.A = accum
        self.seed = seed
        self._perm_epoch = -1
        self._perm: np.ndarray | None = None

    def _perm_for(self, epoch: int) -> np.ndarray:
        if epoch != self._perm_epoch:
            rng = np.random.default_rng([self.seed, epoch])
            self._perm = rng.permutation(self.w.n)
            self._perm_epoch = epoch
        assert self._perm is not None
        return self._perm

    def indices(self, step: int, micro: int) -> np.ndarray:
        if not 0 <= micro < self.A:
            raise ValueError("micro-step out of range")
        start = (step * self.A + micro) * self.B
        out = np.empty(self.B, dtype=np.int64)
        for j in range(self.B):
            g = start + j
            out[j] = self._perm_for(g // self.w.n)[g % self.w.n]
        return out

    def get(self, step: int, micro: int) -> tuple[torch.Tensor, torch.Tensor]:
        rows = np.stack([self.w.window(int(i)) for i in self.indices(step, micro)])
        t = torch.from_numpy(rows.astype(np.int64))
        return t[:, :-1], t[:, 1:]

    def epoch_of(self, step: int) -> float:
        return (step * self.A * self.B) / self.w.n


def val_batches(
    windows: TokenWindows, batch: int, max_windows: int | None = None
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """The first `max_windows` windows in file order, in batches (the last may be smaller)."""
    n = windows.n if max_windows is None else min(max_windows, windows.n)
    for start in range(0, n, batch):
        rows = np.stack([windows.window(i) for i in range(start, min(start + batch, n))])
        t = torch.from_numpy(rows.astype(np.int64))
        yield t[:, :-1], t[:, 1:]


def shard_paths(data_dir: str | os.PathLike, split: str, prefix: str = "shard") -> list[Path]:
    """Shard 0 is validation; the rest are training (see write_shards)."""
    paths = sorted(Path(data_dir).glob(f"{prefix}_*.bin"))
    if not paths:
        raise FileNotFoundError(f"no {prefix}_*.bin shards in {data_dir}")
    return paths[:1] if split == "val" else paths[1:]
