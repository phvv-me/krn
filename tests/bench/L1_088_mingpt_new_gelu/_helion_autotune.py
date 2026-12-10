"""MinGPT's tanh GELU, 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))), with Helion and its default autotuner at
effort quick: the tiles over the input are searched on the first call, outside the timed call, and
ragged tiles are masked by the compiler. FMA contraction is off: the fp fusion switch has one choice."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import EnumFragment
from kbench import setup
from kbench.tensors import hold, to_numpy


# In-process candidates, as Triton's autotuner has them: a subprocess per candidate copies the kb input and runs out of
# memory on a 24 GB card.
@helion.kernel(autotune_effort="quick", autotune_benchmark_subprocess=False)
def new_gelu_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", EnumFragment(choices=(False,)))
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
