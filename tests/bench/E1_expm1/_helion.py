"""Elementary function folder E1 in Helion: expm1, torch.expm1 over 512-element tiles of the input, the 1-D elementwise
form of upstream examples/add.py (revision v1.6.0); the ragged last tile is masked by the compiler, FMA contraction
off; float32 throughout. The tile, 512 elements with 8 warps, is the fastest at the timed size of a sweep of 512 to
16384 elements and 4 or 8 warps on the RTX 5080 (E1_exp at kb and L1_019 at mid; Helion 1.6.0, 2026-11-24), a tie within
1% going to the smaller block, which wastes fewer lanes on short inputs."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[512], num_warps=8, _triton_config_enable_fp_fusion=False))
def expm1(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.expm1(x[tile])
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(expm1)(hold(x, "cuda"))))
