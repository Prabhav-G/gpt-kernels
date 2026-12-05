"""The tensor-core attention kernels (csrc/attention_tc.cu), emulated lane by lane on the CPU
(scripts/emulate_attention_tc.py), against an fp64 reference. Checks fragment layouts, tile
indexing and causal masking on machines without a GPU; the GPU tests remain the authority."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "emulate_attention_tc.py"
_spec = importlib.util.spec_from_file_location("emulate_attention_tc", _PATH)
emu = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(emu)


# (B, H, T, D, seed): partial tiles (17, 80, 130), one exact tile (64), several (b, h)
@pytest.mark.parametrize("case", [(1, 2, 80, 32, 0), (1, 1, 64, 64, 1), (2, 1, 130, 64, 2),
                                  (1, 1, 17, 32, 3)])  # fmt: skip
def test_emulated_kernels_match_reference(case):
    assert emu.run(*case)
