"""GPU MODE problem 5 in Helion: the sum of a float32 vector, in two passes with a fixed order and no atomics.

The flat tile of Helion's examples/add.py (revision v1.6.0) with the body replaced by a tile sum: each 4096-element
tile writes its float32 sum to its own slot of a vector of partials. sum_kernel of examples/sum.py (same revision)
then sums the partials as one row in one program. Two kernels, so each keeps one shape and Helion's fast call path;
FMA contraction off."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

BLOCK = 4096


@helion.kernel(config=helion.Config(block_sizes=[BLOCK], num_warps=8, _triton_config_enable_fp_fusion=False))
def partial_sums_kernel(x: torch.Tensor, partials: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    for tile in hl.tile(x.size(0)):
        partials[tile.id] = x[tile].sum()
    return partials


@helion.kernel(config=helion.Config(block_sizes=[1], num_warps=4, _triton_config_enable_fp_fusion=False))
def sum_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    m, _ = x.size()
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        out[tile_m] = x[tile_m, :].sum(-1)
    return out


def total(x: torch.Tensor) -> torch.Tensor:
    return sum_kernel(partial_sums_kernel(x, x.new_empty(-(-x.numel() // BLOCK))).view(1, -1))


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(total)(hold(x, "cuda"))))
