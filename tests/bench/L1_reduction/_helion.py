"""KernelBench level 1, the reductions over dimension 1 in Helion, one kernel an operation.

The tiled reduction of Helion's examples/sum.py (revision v1.6.0) with the reduced axis moved to dimension 1 and
the torch reduction of each problem inside the tile loop; fixed Configs, 4 warps, no autotuning."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[1, 128, 64], num_warps=4, _triton_config_enable_fp_fusion=False))
def mean_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    b, k, n = x.size()
    out = torch.empty([b, n], dtype=x.dtype, device=x.device)
    for tile_b, tile_n in hl.tile([b, n]):
        acc = hl.zeros([tile_b, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = acc + x[tile_b, tile_k, tile_n].sum(dim=1)
        out[tile_b, tile_n] = acc / k
    return out


@helion.kernel(config=helion.Config(block_sizes=[1, 128, 64], num_warps=4))
def max_kernel(x: torch.Tensor) -> torch.Tensor:
    b, k, n = x.size()
    out = torch.empty([b, n], dtype=x.dtype, device=x.device)
    for tile_b, tile_n in hl.tile([b, n]):
        acc = hl.full([tile_b, tile_n], float("-inf"), dtype=x.dtype)
        for tile_k in hl.tile(k):
            acc = torch.maximum(acc, x[tile_b, tile_k, tile_n].amax(dim=1))
        out[tile_b, tile_n] = acc
    return out


@helion.kernel(config=helion.Config(block_sizes=[1, 128], reduction_loops=[16], num_warps=4))
def argmax_kernel(x: torch.Tensor) -> torch.Tensor:
    b, _, n = x.size()
    out = torch.empty([b, n], dtype=torch.int64, device=x.device)
    for tile_b, tile_n in hl.tile([b, n]):
        out[tile_b, tile_n] = torch.argmax(x[tile_b, :, tile_n], dim=1)
    return out


@helion.kernel(config=helion.Config(block_sizes=[1, 128], reduction_loops=[16], num_warps=4))
def argmin_kernel(x: torch.Tensor) -> torch.Tensor:
    b, _, n = x.size()
    out = torch.empty([b, n], dtype=torch.int64, device=x.device)
    for tile_b, tile_n in hl.tile([b, n]):
        out[tile_b, tile_n] = torch.argmin(x[tile_b, :, tile_n], dim=1)
    return out


@helion.kernel(config=helion.Config(block_sizes=[1, 128, 64], num_warps=4))
def min_kernel(x: torch.Tensor) -> torch.Tensor:
    b, k, n = x.size()
    out = torch.empty([b, n], dtype=x.dtype, device=x.device)
    for tile_b, tile_n in hl.tile([b, n]):
        acc = hl.full([tile_b, tile_n], float("inf"), dtype=x.dtype)
        for tile_k in hl.tile(k):
            acc = torch.minimum(acc, x[tile_b, tile_k, tile_n].amin(dim=1))
        out[tile_b, tile_n] = acc
    return out


VERSIONS = {
    "L1_048_mean_reduction": mean_kernel,
    "L1_049_max_reduction_over_a_dimension": max_kernel,
    "L1_051_argmax_over_a_dimension": argmax_kernel,
    "L1_052_argmin_over_a_dimension": argmin_kernel,
    "L1_053_min_reduction_over_a_dimension": min_kernel,
}


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(VERSIONS[data.problem])(hold(x, "cuda"))))
