"""KernelBench level 1, problem 6 in Helion: C = A @ B of float32 matrices with a large inner dimension, split over K.

The two-stage split-K product of Helion's examples/split_k_barrier.py (revision v1.6.0) as two kernels in place of
its grid-wide hl.barrier, whose persistent launch keeps one program per SM and ran 1.6 times slower: the first cuts K
into SPLIT_K slices and writes one float32 partial product per slice and 128 by 128 output tile, with torch.addmm
lowered to a Triton dot at IEEE float32 and FMA contraction off; the second sums the partials of each output entry with
torch.sum over the slice axis, a tree reduction in the compiler's order, fixed by the Config, so the result is
deterministic but not summed in slice order."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

SPLIT_K = 64


@helion.kernel(
    static_shapes=True,
    dot_precision="ieee",
    config=helion.Config(block_sizes=[128, 128, 32], num_warps=8, num_stages=3, _triton_config_enable_fp_fusion=False),
)
def partial_products(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    m, k = a.size()
    n = b.size(1)
    k_slice = helion.next_power_of_2(helion.cdiv(k, SPLIT_K))
    partials = torch.empty([helion.cdiv(k, k_slice), m, n], dtype=torch.float32, device=a.device)
    for tile_m, tile_n, outer_k in hl.tile([m, n, k], block_size=[None, None, k_slice]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for inner_k in hl.tile(outer_k.begin, outer_k.end):
            acc = torch.addmm(acc, a[tile_m, inner_k], b[inner_k, tile_n])
        partials[outer_k.id, tile_m, tile_n] = acc
    return partials


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[1024], num_warps=4))
def slice_sum(partials: torch.Tensor) -> torch.Tensor:
    size = partials.size(1)
    out = torch.empty([size], dtype=torch.float32, device=partials.device)
    for tile in hl.tile(size):
        out[tile] = torch.sum(partials[:, tile], dim=0)
    return out


def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    partials = partial_products(a, b)
    return slice_sum(partials.view(partials.size(0), -1)).view(a.size(0), b.size(1))


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    a, b = (hold(t, "cuda") for t in data.inputs)
    data.check(to_numpy(bench(matmul)(a, b)))
