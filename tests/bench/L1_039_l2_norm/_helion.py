"""KernelBench level 1, problem 39 in Helion: L2 normalization, each row divided by the square root of its sum of
squares.

The row forms of L1_023's Helion softmax, after Helion's examples/softmax.py (revision v1.6.0). A row of at most
ROW_MAX columns is loaded whole and held in registers (upstream softmax); a longer row, such as the 65535 columns of mid
and kb, sums its squares through 4096-column tiles into a float32 accumulator, then a second pass divides each value
(upstream softmax_two_pass), 32 warps per row, the fastest fixed config on the RTX 4090. FMA contraction off; float32
throughout."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

ROW_MAX = 4096


@helion.kernel(config=helion.Config(block_sizes=[1], num_warps=8, _triton_config_enable_fp_fusion=False))
def l2_norm_row_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        values = x[tile_m, :]
        out[tile_m, :] = values / torch.sqrt((values * values).sum(dim=1))[:, None]
    return out


@helion.kernel(config=helion.Config(block_sizes=[1, 4096], num_warps=32, _triton_config_enable_fp_fusion=False))
def l2_norm_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    m, n = x.size()
    out = torch.empty_like(x)
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    for tile_m in hl.tile(m, block_size=block_m):
        total = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            values = x[tile_m, tile_n]
            total = total + (values * values).sum(dim=1)
        norm = torch.sqrt(total)
        for tile_n in hl.tile(n, block_size=block_n):
            out[tile_m, tile_n] = x[tile_m, tile_n] / norm[:, None]
    return out


def l2_norm(x: torch.Tensor) -> torch.Tensor:
    return l2_norm_row_kernel(x) if x.shape[1] <= ROW_MAX else l2_norm_kernel(x)


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(l2_norm)(hold(x, "cuda"))))
