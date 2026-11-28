"""KernelBench level 1, problem 100 in Helion: the hinge loss, mean(max(0, 1 - predictions * targets)), in two passes
with a fixed order and no atomics.

GM_05's two kernels, after Helion's examples/add.py and examples/sum.py (revision v1.6.0): the flat tile of add.py
over the inputs viewed flat, each 4096-element tile writing its float32 sum of clamped terms to its own slot of a
vector of partials, then sum_kernel of sum.py over the partials as one row, folded 1024 at a time and divided by the
count once. Two kernels, so each keeps one shape and Helion's fast call path; FMA contraction off."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

BLOCK = 4096


@helion.kernel(config=helion.Config(block_sizes=[BLOCK], num_warps=8, _triton_config_enable_fp_fusion=False))
def partial_sums_kernel(predictions: torch.Tensor, targets: torch.Tensor, partials: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    for tile in hl.tile(predictions.size(0)):
        partials[tile.id] = torch.clamp(1.0 - predictions[tile] * targets[tile], min=0.0).sum()
    return partials


@helion.kernel(config=helion.Config(block_sizes=[1, 1024], num_warps=4, _triton_config_enable_fp_fusion=False))
def mean_kernel(x: torch.Tensor, divisor: float) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    m, n = x.size()
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    for tile_m in hl.tile(m, block_size=block_m):
        acc = hl.zeros([tile_m, block_n], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            acc = acc + x[tile_m, tile_n]
        out[tile_m] = acc.sum(-1) / divisor
    return out


def hinge(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    n = predictions.numel()
    partials = partial_sums_kernel(predictions.view(-1), targets.view(-1), predictions.new_empty(-(-n // BLOCK)))
    return mean_kernel(partials.view(1, -1), float(n))


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    predictions, targets = (hold(x, "cuda") for x in data.inputs)
    data.check(to_numpy(bench(hinge)(predictions, targets)))
