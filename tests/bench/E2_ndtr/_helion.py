"""Special function folder E2 in Helion: ndtr as erfc(-x / sqrt 2) / 2 (DLMF 7.2.2 with 7.18.2), which keeps the lower
tail's relative accuracy (2.9e-6 at worst on [-6, 6]); torch.special.ndtr lowers to (1 + erf(x / sqrt 2)) / 2, whose
cancellation below zero leaves values near -6 with no correct digit. In 1024-element tiles over the flat input, the 1-D
elementwise form of upstream examples/add.py (revision v1.6.0); the ragged last tile is masked by the compiler, FMA
contraction off."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[1024], num_warps=4, _triton_config_enable_fp_fusion=False))
def ndtr(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[tile] = 0.5 * torch.erfc(v * -0.7071067811865476)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(ndtr)(hold(x, "cuda"))))
