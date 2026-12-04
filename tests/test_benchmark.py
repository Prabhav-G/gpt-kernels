import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from gptk.benchmark import Timing, bandwidth_gbs, pct, read_hardware, time_fn, write_results

ROOT = Path(__file__).resolve().parents[1]


def test_timing_stats():
    t = Timing.from_samples([3.0, 1.0, 2.0, 10.0], warmup=5, l2_flushed=True)
    assert (t.median_ms, t.min_ms, t.max_ms, t.runs) == (2.5, 1.0, 10.0, 4)
    with pytest.raises(ValueError):
        Timing.from_samples([], 0, False)


def test_time_fn_counts_calls():
    calls = []
    t = time_fn(lambda: calls.append(1), warmup=3, runs=7)
    assert len(calls) == 10 and t.runs == 7 and t.warmup == 3


def test_bandwidth_and_pct():
    assert bandwidth_gbs(2 * 10**9, 1000.0) == pytest.approx(2.0)
    assert pct(1.0, 4.0) == 25.0 and pct(1.0, None) is None


def test_read_hardware_parses_table(tmp_path):
    p = tmp_path / "HW.md"
    p.write_text(
        "| ID | Machine | GPU | Driver | CUDA | Peak dense bf16 tensor (TFLOP/s) | "
        "Peak memory bandwidth (GB/s) | Source |\n|---|---|---|---|---|---|---|---|\n"
        "| HW-0 | Mac | none | — | — | — | — | — |\n"
        "| HW-7 | pod | H100 SXM | 550 | 12.6 | 989.4 | 3,350 | [datasheet](x) |\n"
    )
    hw = read_hardware("HW-7", p)
    assert hw.gpu == "H100 SXM" and hw.peak_bf16_tflops == 989.4 and hw.peak_bw_gbs == 3350
    assert read_hardware("HW-0", p).peak_bf16_tflops is None
    with pytest.raises(KeyError):
        read_hardware("HW-9", p)
    assert read_hardware("HW-0").gpu.startswith("none")  # the real file parses


def test_write_results(tmp_path):
    path = write_results([{"a": 1}, {"a": 2, "b": 3}], tmp_path, "x", env={"gpu": None})
    rows = list(csv.DictReader(open(path)))
    assert rows == [{"a": "1", "b": ""}, {"a": "2", "b": "3"}]
    assert json.loads((tmp_path / "x.env.json").read_text()) == {"gpu": None}


def test_train_throughput_script_runs_on_cpu(tmp_path):
    model = '{"vocab_size": 128, "block_size": 32, "n_layer": 1, "n_head": 2, "n_embd": 32}'
    cmd = [sys.executable, str(ROOT / "bench" / "train_throughput.py"), "--device", "cpu",
           "--model", model, "--micro-batch", "2", "--warmup", "1", "--runs", "3",
           "--out", str(tmp_path)]  # fmt: skip
    subprocess.run(cmd, check=True, capture_output=True, cwd=ROOT)
    row = next(csv.DictReader(open(tmp_path / "train_throughput.csv")))
    assert row["runs"] == "3" and float(row["tok_per_s_median"]) > 0
    assert row["precision"] == "fp32"
