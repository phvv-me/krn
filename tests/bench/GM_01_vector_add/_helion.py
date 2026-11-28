"""GPU MODE problem 1 in Helion: a + b, upstream examples/add.py (revision v1.6.0) on equal float32 vectors, so
without its broadcast and type promotion, in 1024-element tiles; the ragged last tile is masked by the compiler."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[1024], num_warps=4, _triton_config_enable_fp_fusion=False))
def vector_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty_like(a)
    for tile in hl.tile(out.size(0)):
        out[tile] = a[tile] + b[tile]
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    a, b = data.inputs
    data.check(to_numpy(bench(vector_add)(hold(a, "cuda"), hold(b, "cuda"))))
