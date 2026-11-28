"""KernelBench level 1, problem 95 in Helion: the cross entropy loss, the mean over rows of logsumexp(logits) minus the
logit of the target class, in two passes with a fixed order and no atomics.

Kernel one is the streamed row form of L1_024's Helion log softmax, after softmax_two_pass of Helion's
examples/softmax.py (revision v1.6.0): each row walks 4096-column tiles carrying its running maximum and scaled sum,
and picks the logit of its class, floor(u times classes) clipped to the last class as `_torch.py` derives it, by
matching the tile's column indices, then writes its log-sum-exp minus that logit to a vector of row losses. Kernel two
is GM_05's sum_kernel of examples/sum.py over the row losses as one row, folded 1024 at a time and divided by the row
count once. Two kernels, so each keeps one shape and Helion's fast call path; fast_math left off, so exp and log are
exact; FMA contraction off; float32 throughout."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[1, 4096], num_warps=8, _triton_config_enable_fp_fusion=False))
def row_losses_kernel(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    m, n = logits.size()
    out = torch.empty([m], dtype=torch.float32, device=logits.device)
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    for tile_m in hl.tile(m, block_size=block_m):
        labels = torch.clamp(torch.floor(targets[tile_m] * n).to(torch.int32), max=n - 1)
        mi = hl.full([tile_m], float("-inf"), dtype=torch.float32)
        di = hl.zeros([tile_m], dtype=torch.float32)
        picked = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            values = logits[tile_m, tile_n]
            mi_next = torch.maximum(mi, torch.amax(values, dim=1))
            di = di * torch.exp(mi - mi_next) + torch.exp(values - mi_next[:, None]).sum(dim=1)
            mi = mi_next
            picked = picked + torch.where(tile_n.index[None, :] == labels[:, None], values, 0.0).sum(dim=1)
        out[tile_m] = mi + torch.log(di) - picked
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


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return mean_kernel(row_losses_kernel(logits, targets).view(1, -1), float(logits.shape[0]))


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    logits, targets = (hold(x, "cuda") for x in data.inputs)
    data.check(to_numpy(bench(cross_entropy)(logits, targets)))
