"""MinGPT's tanh GELU, 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))), with Helion: 16 by 1024 tiles over the input,
ragged tiles masked by the compiler, FMA contraction off."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[16, 1024], num_warps=4, _triton_config_enable_fp_fusion=False))
def new_gelu_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    b, d = x.size()
    out = torch.empty_like(x)
    for tile_b, tile_d in hl.tile([b, d]):
        v = x[tile_b, tile_d]
        out[tile_b, tile_d] = 0.5 * v * (1.0 + torch.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)))
    return out


def new_gelu(x: torch.Tensor) -> torch.Tensor:
    out = new_gelu_kernel(x)
    torch.cuda.synchronize()
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(new_gelu)(hold(x, "cuda"))))
