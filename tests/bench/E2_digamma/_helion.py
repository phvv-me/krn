"""Special function folder E2 in Helion: digamma in torch ops, since Helion 1.6.0 cannot lower torch.digamma
(InductorLoweringError on Inductor's NullHandler): the recurrence psi(x) = psi(x + 1) - 1/x (Abramowitz and Stegun
6.3.5) lifts x past 6, where the asymptotic series of A&S 6.3.18 through x^-10 is within 1e-11; valid for x > 0, the
folder's range. In 1024-element tiles over the flat input, the 1-D elementwise form of upstream examples/add.py
(revision v1.6.0); the ragged last tile is masked by the compiler, FMA contraction off."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[1024], num_warps=4, _triton_config_enable_fp_fusion=False))
def digamma(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        shift = torch.zeros_like(v)
        for _ in hl.static_range(6):
            low = v < 6.0
            shift = shift + torch.where(low, 1.0 / v, 0.0)
            v = torch.where(low, v + 1.0, v)
        r = 1.0 / (v * v)
        series = r * (1.0 / 12 - r * (1.0 / 120 - r * (1.0 / 252 - r * (1.0 / 240 - r / 132))))
        out[tile] = torch.log(v) - 0.5 / v - series - shift
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(digamma)(hold(x, "cuda"))))
