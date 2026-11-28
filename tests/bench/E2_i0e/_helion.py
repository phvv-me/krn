"""Special function folder E2 in Helion: i0e as exp(-|x|) I0(x), SciPy's definition, with torch.i0 and torch.exp, since
Helion 1.6.0 cannot lower torch.special.i0e (InductorLoweringError on Inductor's NullHandler); I0(50) = 2.9e20 fits
float32, so neither factor overflows or underflows on the folder's range [-50, 50]. In 1024-element tiles over the flat
input, the 1-D elementwise form of upstream examples/add.py (revision v1.6.0); the ragged last tile is masked by the
compiler, FMA contraction off."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[1024], num_warps=4, _triton_config_enable_fp_fusion=False))
def i0e(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[tile] = torch.i0(v) * torch.exp(-v.abs())
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(i0e)(hold(x, "cuda"))))
