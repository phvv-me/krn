"""Special function folder E2 in Helion: gamma, which torch lacks, as exp(lgamma(x)) in torch ops, the same form as
this folder's _torch.py; valid where gamma is positive, the folder's range [0.5, 20]. In 1024-element
tiles over the flat input, the 1-D elementwise form of upstream examples/add.py (revision v1.6.0); the ragged last
tile is masked by the compiler, FMA contraction off."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[1024], num_warps=4, _triton_config_enable_fp_fusion=False))
def gamma(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.lgamma(x[tile]).exp()
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(gamma)(hold(x, "cuda"))))
