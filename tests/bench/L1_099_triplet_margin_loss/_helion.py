"""KernelBench level 1, problem 99 in Helion: the triplet margin loss with margin 1, the mean over rows of max(0,
d(a, p) - d(a, n) + 1), with d the Euclidean norm of x - y + eps as torch's pairwise_distance defines it, in two
passes with a fixed order and no atomics.

Kernel one is the streamed row form of L1_023's Helion softmax, after softmax_two_pass of Helion's examples/softmax.py
(revision v1.6.0): each row walks 2048-feature tiles adding each tile's float32 sums of squares to its two running
sums, so the masked lanes of a ragged tile add nothing, and writes the clamped difference of the two square roots to a
vector of row losses. Kernel two is GM_05's sum_kernel of examples/sum.py over the row losses as one row, folded 1024
at a time and divided by the row count once. Two kernels, so each keeps one shape and Helion's fast call path;
fast_math left off, so sqrt is exact; FMA contraction off."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

MARGIN, EPS = 1.0, 1e-6


@helion.kernel(config=helion.Config(block_sizes=[1, 2048], num_warps=8, _triton_config_enable_fp_fusion=False))
def row_losses_kernel(anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    m, n = anchor.size()
    out = torch.empty([m], dtype=torch.float32, device=anchor.device)
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    for tile_m in hl.tile(m, block_size=block_m):
        to_positive = hl.zeros([tile_m], dtype=torch.float32)
        to_negative = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            a = anchor[tile_m, tile_n]
            dp = a - positive[tile_m, tile_n] + EPS
            dn = a - negative[tile_m, tile_n] + EPS
            to_positive = to_positive + (dp * dp).sum(dim=1)
            to_negative = to_negative + (dn * dn).sum(dim=1)
        out[tile_m] = torch.clamp(torch.sqrt(to_positive) - torch.sqrt(to_negative) + MARGIN, min=0.0)
    return out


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


def triplet(anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
    return mean_kernel(row_losses_kernel(anchor, positive, negative).view(1, -1), float(anchor.shape[0]))


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    anchor, positive, negative = (hold(x, "cuda") for x in data.inputs)
    data.check(to_numpy(bench(triplet)(anchor, positive, negative)))
