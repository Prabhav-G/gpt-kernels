import json
import math

import pytest

from gptk.equivalence import DELTA, FINAL_STEP, analyze, t_quantile, tost


@pytest.mark.parametrize(("df", "q"), [(1, 6.313752), (2, 2.919986), (4, 2.131847),
                                       (10, 1.812461), (30, 1.697261)])  # fmt: skip
def test_t_quantile_matches_tables(df, q):
    """95th percentiles of Student's t (standard tables)."""
    assert t_quantile(0.95, df) == pytest.approx(q, abs=2e-6)


def test_tost_by_hand():
    r = tost([0.001, -0.002, 0.004])
    mean = 0.001
    sd = math.sqrt(((0.0) ** 2 + 0.003**2 + 0.003**2) / 2)
    half = 2.919986 * sd / math.sqrt(3)
    assert r.mean == pytest.approx(mean)
    assert r.sd == pytest.approx(sd)
    assert (r.ci_low, r.ci_high) == pytest.approx((mean - half, mean + half), abs=1e-8)
    assert r.equivalent


def test_tost_rejects_a_shift_and_a_wide_interval():
    assert not tost([0.025, 0.026, 0.024]).equivalent  # clearly shifted beyond the margin
    assert not tost([0.015, -0.015, 0.0]).equivalent  # mean 0 but too noisy to show it
    assert tost([0.0, 0.0, 0.0]).equivalent


def _write_run(root, name, finals, nan=False):
    d = root / name
    d.mkdir(parents=True)
    with open(d / "log.jsonl", "w") as f:
        for step in range(FINAL_STEP + 1):
            rec = {"step": step, "loss": float("nan") if nan and step == 5 else 4.0}
            if (step + 1) % 50 == 0:
                rec["val_loss"] = finals
            f.write(json.dumps(rec) + "\n")


def test_analyze_end_to_end(tmp_path):
    for s, base in zip((1, 2, 3), (3.90, 3.95, 3.92), strict=True):
        _write_run(tmp_path, f"torch_s{s}", base)
        _write_run(tmp_path, f"cuda_s{s}", base + 0.001 * s)
        _write_run(tmp_path, f"triton_s{s}", base + 0.05)
    _write_run(tmp_path, "torch_s1_repeat", 3.9002)
    out = analyze(tmp_path)
    cuda_line = next(l for l in out.splitlines() if l.strip().startswith("cuda: mean diff"))
    triton_line = next(l for l in out.splitlines() if l.strip().startswith("triton: mean diff"))
    assert cuda_line.endswith(": EQUIVALENT") and "+0.00200" in cuda_line
    assert "NOT SHOWN EQUIVALENT" in triton_line
    assert "run-to-run floor (torch s1 repeated): +0.00020" in out
    assert f"+/-{DELTA}" in cuda_line


def test_analyze_missing_run_is_not_equivalent(tmp_path):
    for s in (1, 2, 3):
        _write_run(tmp_path, f"torch_s{s}", 3.9)
        _write_run(tmp_path, f"triton_s{s}", 3.9)
    _write_run(tmp_path, "cuda_s1", 3.9)
    out = analyze(tmp_path)
    assert "cuda: incomplete" in out
    assert "triton: mean diff +0.00000" in out


def test_non_finite_loss_is_refused(tmp_path):
    for s in (1, 2, 3):
        _write_run(tmp_path, f"torch_s{s}", 3.9)
    _write_run(tmp_path, "cuda_s1", 3.9, nan=True)
    with pytest.raises(ValueError, match="non-finite"):
        analyze(tmp_path)


def test_analyze_runs_split_over_two_directories(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for s, base in zip((1, 2, 3), (3.90, 3.95, 3.92), strict=True):
        _write_run(a, f"torch_s{s}", base)
        _write_run(a if s < 3 else b, f"cuda_s{s}", base + 0.001 * s)
        _write_run(a if s < 3 else b, f"triton_s{s}", base + 0.05)
    _write_run(b, "torch_s1_repeat", 3.9002)
    split = analyze(a, b)
    _write_run(tmp_path / "one", "x", 0.0)  # build the same runs in one directory to compare
    one = tmp_path / "one"
    for s, base in zip((1, 2, 3), (3.90, 3.95, 3.92), strict=True):
        _write_run(one, f"torch_s{s}", base)
        _write_run(one, f"cuda_s{s}", base + 0.001 * s)
        _write_run(one, f"triton_s{s}", base + 0.05)
    _write_run(one, "torch_s1_repeat", 3.9002)
    assert split.splitlines()[1:] == analyze(one).splitlines()[1:]


def test_analyze_refuses_a_run_found_twice(tmp_path):
    _write_run(tmp_path / "a", "cuda_s1", 3.9)
    _write_run(tmp_path / "b", "cuda_s1", 3.9)
    with pytest.raises(ValueError, match="more than one"):
        analyze(tmp_path / "a", tmp_path / "b")
