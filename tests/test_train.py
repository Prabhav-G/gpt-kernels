import itertools
import json
import math

import numpy as np
import pytest
import torch

from gptk.data import write_shards
from gptk.train import TrainConfig, lr_at, train

TINY_MODEL = {"vocab_size": 128, "block_size": 32, "n_layer": 2, "n_head": 2, "n_embd": 32}


@pytest.fixture
def data_dir(tmp_path):
    rng = np.random.default_rng(0)
    # Markov-ish documents so the loss has something to learn
    docs = []
    for _ in range(300):
        start = int(rng.integers(0, 100))
        docs.append([(start + 3 * i) % 100 for i in range(int(rng.integers(5, 60)))])
    write_shards(docs, tmp_path / "data", shard_tokens=4000, val_tokens=1000, eot=127)
    return tmp_path / "data"


def _cfg(data_dir, out, **kw):
    base = dict(
        data_dir=str(data_dir),
        out_dir=str(out),
        micro_batch=4,
        seq_len=32,
        batch_tokens=256,
        max_steps=8,
        warmup_steps=2,
        lr=3e-3,
        val_every=4,
        val_windows=16,
        ckpt_every=0,
        device="cpu",
        model=TINY_MODEL,
    )
    base.update(kw)
    return TrainConfig(**base)


def test_lr_schedule():
    c = TrainConfig(max_steps=100, warmup_steps=10, lr=1.0, min_lr_frac=0.1)
    assert lr_at(0, c) == pytest.approx(0.1)
    assert lr_at(9, c) == pytest.approx(1.0)
    assert lr_at(10, c) == pytest.approx(1.0)
    assert lr_at(55, c) == pytest.approx(0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * 0.5)))
    assert lr_at(100, c) == pytest.approx(0.1)
    decay = [lr_at(s, c) for s in range(10, 100)]
    assert all(a >= b for a, b in itertools.pairwise(decay))


def test_accumulation_steps():
    assert TrainConfig(micro_batch=16, seq_len=1024, batch_tokens=524_288).accum == 32
    with pytest.raises(ValueError):
        _ = TrainConfig(micro_batch=3, seq_len=1024, batch_tokens=524_288).accum


def test_training_reduces_loss(data_dir, tmp_path):
    h = train(_cfg(data_dir, tmp_path / "r", max_steps=40, val_every=40), log=lambda s: None)
    hist = h["history"]
    assert hist[-1]["loss"] < hist[0]["loss"] - 1.0
    assert hist[-1]["val_loss"] < math.log(128)


def test_resume_is_bit_exact_on_cpu(data_dir, tmp_path):
    torch.set_num_threads(1)
    full = train(_cfg(data_dir, tmp_path / "full"), log=lambda s: None)
    part1 = train(_cfg(data_dir, tmp_path / "split", stop_at=3, ckpt_every=100), log=lambda s: None)
    part2 = train(_cfg(data_dir, tmp_path / "split", ckpt_every=100), log=lambda s: None)
    assert len(part1["history"]) == 3 and part2["history"][0]["step"] == 3
    split_hist = part1["history"] + part2["history"]
    keys = ("step", "loss", "lr", "grad_norm")
    assert [[r[k] for k in keys] for r in split_hist] == [
        [r[k] for k in keys] for r in full["history"]
    ]
    assert [r.get("val_loss") for r in split_hist] == [r.get("val_loss") for r in full["history"]]
    for (n, a), (_, b) in zip(
        full["model"].state_dict().items(), part2["model"].state_dict().items(), strict=True
    ):
        assert torch.equal(a, b), n
    logged = [json.loads(l) for l in (tmp_path / "split" / "log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in logged] == list(range(8))


def test_resume_refuses_a_changed_dataset(data_dir, tmp_path):
    train(_cfg(data_dir, tmp_path / "r", stop_at=2, ckpt_every=100), log=lambda s: None)
    with pytest.raises(RuntimeError, match="different dataset"):
        train(_cfg(data_dir, tmp_path / "r", seed=99), log=lambda s: None)


def test_resume_refuses_changed_training_settings(data_dir, tmp_path):
    train(_cfg(data_dir, tmp_path / "r", stop_at=2, ckpt_every=100), log=lambda s: None)
    with pytest.raises(RuntimeError, match="batch_tokens"):
        train(_cfg(data_dir, tmp_path / "r", batch_tokens=512), log=lambda s: None)
    # cadence and output settings may change
    h = train(_cfg(data_dir, tmp_path / "r", val_every=0, ckpt_every=100), log=lambda s: None)
    assert h["history"][0]["step"] == 2


def test_non_finite_loss_stops_the_run(data_dir, tmp_path):
    with pytest.raises(FloatingPointError):
        train(_cfg(data_dir, tmp_path / "r", lr=1e6, max_steps=50), log=lambda s: None)
