import numpy as np
import pytest

from gptk.config import EOT_TOKEN
from gptk.data import (
    TokenWindows,
    TrainBatches,
    open_shard,
    sha256_file,
    shard_paths,
    val_batches,
    write_shards,
)


def _docs(n, seed=0, vocab=1000):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, vocab, rng.integers(1, 40)).tolist() for _ in range(n)]


def test_write_shards_layout_and_content(tmp_path):
    docs = _docs(200)
    infos = write_shards(docs, tmp_path, shard_tokens=500, val_tokens=300)
    stream = np.concatenate([[EOT_TOKEN, *d] for d in docs])
    assert infos[0].split == "val" and infos[0].tokens == 300
    assert all(i.split == "train" for i in infos[1:])
    assert all(i.tokens == 500 for i in infos[1:-1]) and 0 < infos[-1].tokens <= 500
    got = np.concatenate([open_shard(tmp_path / i.name) for i in infos])
    assert np.array_equal(got, stream)  # nothing lost, reordered or duplicated
    for i in infos:
        assert sha256_file(tmp_path / i.name) == i.sha256
        assert i.bytes == 2 * i.tokens


def test_write_shards_total_cutoff(tmp_path):
    infos = write_shards(_docs(200), tmp_path, shard_tokens=500, val_tokens=300, total_tokens=1234)
    assert sum(i.tokens for i in infos) == 1234


def test_write_shards_rejects_out_of_range_tokens(tmp_path):
    with pytest.raises(ValueError):
        write_shards([[70000]], tmp_path, 10, 10)


def test_windows_cover_each_target_once(tmp_path):
    rng = np.random.default_rng(0)
    for k, n in enumerate((101, 64, 7)):
        rng.integers(0, 60000, n).astype("<u2").tofile(tmp_path / f"shard_{k:04d}.bin")
    w = TokenWindows(sorted(tmp_path.glob("*.bin")), seq_len=16)
    assert len(w) == (100 // 16) + (63 // 16) + 0
    a = open_shard(tmp_path / "shard_0000.bin")
    assert np.array_equal(w.window(1), a[16:33])
    assert np.array_equal(w.window(6), open_shard(tmp_path / "shard_0001.bin")[:17])
    # targets of consecutive windows in one shard tile it without overlap
    assert np.array_equal(np.concatenate([w.window(i)[1:] for i in range(6)]), a[1:97])


@pytest.fixture
def windows(tmp_path):
    np.arange(10 * 8 + 1, dtype="<u2").tofile(tmp_path / "shard_0001.bin")
    return TokenWindows([tmp_path / "shard_0001.bin"], seq_len=8)  # 10 windows


def test_batches_are_a_pure_function_of_seed_and_step(windows):
    a = TrainBatches(windows, micro_batch=2, accum=2, seed=7)
    b = TrainBatches(windows, micro_batch=2, accum=2, seed=7)
    for step, micro in [(0, 0), (3, 1), (1, 0), (0, 0), (12, 1)]:  # any order
        xa, ya = a.get(step, micro)
        xb, yb = b.get(step, micro)
        assert xa.equal(xb) and ya.equal(yb)
        assert xa[:, 1:].equal(ya[:, :-1])  # targets are inputs shifted by one
    c = TrainBatches(windows, micro_batch=2, accum=2, seed=8)
    assert not all(a.indices(s, 0).tolist() == c.indices(s, 0).tolist() for s in range(3))


def test_each_epoch_visits_every_window_once(windows):
    b = TrainBatches(windows, micro_batch=5, accum=1, seed=3)
    first = np.concatenate([b.indices(s, 0) for s in range(2)])
    second = np.concatenate([b.indices(s, 0) for s in range(2, 4)])
    assert sorted(first.tolist()) == list(range(10)) == sorted(second.tolist())
    assert first.tolist() != second.tolist()  # a new order each epoch


def test_val_batches_in_file_order(windows):
    xs = [x for x, _ in val_batches(windows, batch=4, max_windows=6)]
    assert [len(x) for x in xs] == [4, 2]
    assert xs[0][1, 0].item() == 8 and xs[1][1, 0].item() == 40


def test_shard_paths_split(tmp_path):
    for k in range(3):
        np.zeros(4, dtype="<u2").tofile(tmp_path / f"shard_{k:04d}.bin")
    assert [p.name for p in shard_paths(tmp_path, "val")] == ["shard_0000.bin"]
    assert [p.name for p in shard_paths(tmp_path, "train")] == ["shard_0001.bin", "shard_0002.bin"]
