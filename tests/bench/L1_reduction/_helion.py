"""The reductions in Helion, with fixed Configs and no autotuning.

Over dimension 1, the tiled reduction of Helion's examples/sum.py (revision v1.6.0) with the reduced axis moved there:
each program owns one batch row and a tile of 128 columns, and folds dim1 in 64-element tiles into a float32
accumulator, or takes torch.argmax or argmin of its columns.

The sum of a whole vector takes two passes with a fixed order and no atomics: each 4096-element tile, the flat tile of
examples/add.py, writes its float32 sum to its own slot of a vector of partials, and sum_kernel of examples/sum.py then
sums the partials as one row in one program. Two kernels, so each keeps one shape and Helion's fast call path."""

from collections.abc import Callable
from functools import partial

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

BLOCK = 4096
type Unary = Callable[[torch.Tensor], torch.Tensor]
type Joined = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
type Finished = Callable[[torch.Tensor, int], torch.Tensor]


@helion.kernel(config=helion.Config(block_sizes=[1, 128, 64], num_warps=4, _triton_config_enable_fp_fusion=False))
def value_kernel(x: torch.Tensor, start: float, of_tile: Unary, join: Joined, finish: Finished) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    b, k, n = x.size()
    out = torch.empty([b, n], dtype=x.dtype, device=x.device)
    for tile_b, tile_n in hl.tile([b, n]):
        acc = hl.full([tile_b, tile_n], start, dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = join(acc, of_tile(x[tile_b, tile_k, tile_n].to(torch.float32)))
        out[tile_b, tile_n] = finish(acc, k)
    return out


@helion.kernel(config=helion.Config(block_sizes=[1, 128], reduction_loops=[16], num_warps=4))
def argument_kernel(x: torch.Tensor, of_column: Unary) -> torch.Tensor:
    b, _, n = x.size()
    out = torch.empty([b, n], dtype=torch.int64, device=x.device)
    for tile_b, tile_n in hl.tile([b, n]):
        out[tile_b, tile_n] = of_column(x[tile_b, :, tile_n])
    return out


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


def summed(v: torch.Tensor) -> torch.Tensor:
    return v.sum(dim=1)


def averaged(acc: torch.Tensor, count: int) -> torch.Tensor:
    return acc / count


def kept(acc: torch.Tensor, count: int) -> torch.Tensor:
    return acc


def largest(v: torch.Tensor) -> torch.Tensor:
    return v.amax(dim=1)


def smallest(v: torch.Tensor) -> torch.Tensor:
    return v.amin(dim=1)


def first_largest(v: torch.Tensor) -> torch.Tensor:
    return torch.argmax(v, dim=1)


def first_smallest(v: torch.Tensor) -> torch.Tensor:
    return torch.argmin(v, dim=1)


VERSIONS = {
    "sum": partial(value_kernel, start=0.0, of_tile=summed, join=torch.add, finish=kept),
    "mean": partial(value_kernel, start=0.0, of_tile=summed, join=torch.add, finish=averaged),
    "max": partial(value_kernel, start=float("-inf"), of_tile=largest, join=torch.maximum, finish=kept),
    "min": partial(value_kernel, start=float("inf"), of_tile=smallest, join=torch.minimum, finish=kept),
    "argmax": partial(argument_kernel, of_column=first_largest),
    "argmin": partial(argument_kernel, of_column=first_smallest),
}


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    result = bench(total if data.params.get("whole") else VERSIONS[data.params["op"]])(hold(x, "cuda"))
    data.check(to_numpy(result.unsqueeze(1) if data.params.get("keepdims") else result))
